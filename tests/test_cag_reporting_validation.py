"""Regression cases for cache-aware portable evidence admission."""

from pathlib import Path
from urllib.request import Request

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contextra.anthropic import AnthropicProvider
from contextra.cache import CacheUsage, summarize_cache
from contextra.config import ExperimentConfig
from contextra.generators import generate_scenario_dataset
from contextra.jsonio import Json, ReportingError, as_array, as_object, as_string
from contextra.reporting import compare_runs, project_run
from contextra.reporting_model import (
    _project_cache_summaries,
    _validate_cache_partition_summary,
    build_comparison_payload,
    compute_content_sha256,
    validate_comparison_payload,
    validate_projection_payload,
)
from contextra.runner import run_experiment
from tests.test_anthropic import native_config, reply


def _validate(document: dict[str, Json]) -> dict[str, Json]:
    document["content_sha256"] = compute_content_sha256(document)
    if "runs" in document:
        return validate_comparison_payload(document)
    return validate_projection_payload(document)


@pytest.fixture
def offline_projection(tmp_path: Path) -> dict[str, Json]:
    config = ExperimentConfig.from_dict(
        {"dataset": {"path": "."}, "strategies": {"enabled": ["full_context", "cag"]}}
    )
    dataset = generate_scenario_dataset("ref-014-repeated-query-caching").dataset
    result = run_experiment(config, dataset=dataset, output_dir=tmp_path, clock=lambda: 0)
    return project_run(tmp_path / as_string(result.run["run_id"]) / "result.json").to_dict()


def _refresh_cache(projection: dict[str, Json]) -> None:
    cache = as_object(projection["generation_cache"])
    rows = list(map(as_object, as_array(projection["observations"])))
    strategies = as_array(as_object(projection["workload"])["configured_strategies"])
    cache["summaries"] = _project_cache_summaries(rows, list(map(as_string, strategies)))


@pytest.mark.parametrize("mutation", ["reorder", "population", "drop"])
def test_cache_workload_admission(offline_projection: dict[str, Json], mutation: str) -> None:
    assert _validate(offline_projection) == offline_projection
    rows = as_array(offline_projection["observations"])
    if mutation == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "population":
        summaries = as_array(offline_projection["strategies"])
        population = as_object(as_object(summaries[0])["population"])
        population["answerable_completed"] = 2
    else:
        del rows[-1]
    _refresh_cache(offline_projection)
    with pytest.raises(ReportingError, match="population|question-major|scheduled"):
        _validate(offline_projection)


@pytest.mark.parametrize("gap", [299_999.999999, 300_000.0, 300_000.000001])
def test_simulated_rewrite_requires_expiry(offline_projection: dict[str, Json], gap: float) -> None:
    rows = as_array(offline_projection["observations"])
    evidence = as_object(as_object(rows[3])["cache"])
    usage = as_object(evidence["usage"])
    usage["write"], usage["read"] = usage["read"], 0
    evidence["activity"] = "write"
    # Expiry uses elapsed time across both dispatches, including the unmarked control.
    as_object(as_object(rows[2])["cache"])["inter_request_ms"] = 150_000.0
    evidence["inter_request_ms"] = gap - 150_000.0
    _refresh_cache(offline_projection)
    if gap < 300_000.0:
        with pytest.raises(ReportingError, match="simulated cache lifecycle"):
            _validate(offline_projection)
    else:
        assert _validate(offline_projection) == offline_projection


def test_simulated_prefix_identity_is_fixed(offline_projection: dict[str, Json]) -> None:
    rows = list(map(as_object, as_array(offline_projection["observations"])))
    evidence = [as_object(row["cache"]) for row in rows if row["strategy_id"] == "cag"]
    original = evidence[0]["prefix_sha256"]
    replacement = "a" * 64
    assert replacement != original
    for item in evidence:
        item["prefix_sha256"] = replacement
    # A portable digest is a linkage identifier and can differ across runs.
    assert _validate(offline_projection) == offline_projection

    evidence[0]["prefix_sha256"] = original
    usage = as_object(evidence[1]["usage"])
    usage["write"], usage["read"] = usage["read"], 0
    evidence[1]["activity"] = "write"
    for attempt, item in enumerate(evidence[1:], 1):
        item["attempt"] = attempt
    _refresh_cache(offline_projection)
    with pytest.raises(ReportingError, match="constructed CAG prefix changed"):
        _validate(offline_projection)


@pytest.mark.parametrize("strategy", ["full_context", "cag"])
def test_comparison_cache_counts_all_scheduled_rows(
    offline_projection: dict[str, Json], strategy: str
) -> None:
    comparison = build_comparison_payload([offline_projection, offline_projection])
    assert _validate(comparison) == comparison
    run = as_object(as_array(comparison["runs"])[1])
    summaries = as_object(as_object(run["generation_cache"])["summaries"])
    rows = list(map(as_object, as_array(offline_projection["observations"])))
    reduced = _project_cache_summaries(rows[:-2], ["full_context", "cag"])
    summaries[strategy] = reduced[strategy]
    with pytest.raises(ReportingError, match="cache summary scheduled population mismatch"):
        _validate(comparison)


@pytest.mark.parametrize("partial", [False, True])
def test_native_mixed_execution_keeps_generation_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    partial: bool,
) -> None:
    monkeypatch.setenv("CONTEXTRA_TEST_NATIVE_KEY", "synthetic-validation-only")
    raw = native_config().effective_config()
    raw["strategies"] = {"enabled": ["full_context", "cag", "dense_rag"]}
    raw["embedding"] = {"kind": "offline"}
    config = ExperimentConfig.from_dict(raw)
    dataset = generate_scenario_dataset("ref-014-repeated-query-caching").dataset

    def transport(request: Request, timeout: float) -> bytes:
        # A native rewrite can occur immediately even with the same prefix.
        assert isinstance(request.data, bytes)
        marked = b"cache_control" in request.data
        counts: dict[str, Json] = {
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 120 if marked else 0,
        }
        if not partial:
            counts.update(input_tokens=10, output_tokens=2)
        return reply(counts)

    result = run_experiment(
        config,
        dataset=dataset,
        provider=AnthropicProvider(config.provider_identity, transport),
        output_dir=tmp_path,
        clock=lambda: 0,
    )
    projection = project_run(
        tmp_path / as_string(result.run["run_id"]) / "result.json",
        dataset=dataset,
        evaluator="eval-v1",
    )
    comparison = compare_runs(
        [projection, projection], strategy_pairs=[("full_context", "cag")]
    ).to_dict()
    run = as_object(as_array(comparison["runs"])[0])
    assert run["execution_mode"] == "mixed_or_unknown"
    if partial:
        assert as_object(run["generation_provenance"])["reported_token_source"] is None
        assert comparison["classification"] == "exploratory"
        pair = as_object(as_array(comparison["cache_pairs"])[0])
        assert pair["control_cache_status"] == "reported_no_activity"
        assert pair["treatment_telemetry_complete"] is True
        assert _validate(comparison) == comparison
        for item in map(as_object, as_array(comparison["runs"])):
            as_object(item["generation_cache"])["source"] = "endpoint"
        pair["qualification"] = "controlled"
        comparison["classification"] = "controlled"
        with pytest.raises(ReportingError, match="cache pair|cache qualification"):
            _validate(comparison)
        return
    assert as_object(run["generation_provenance"])["reported_token_source"] == "simulated_transport"
    assert comparison["classification"] == "controlled"
    assert _validate(comparison) == comparison
    as_object(run["generation_cache"])["source"] = "endpoint"
    with pytest.raises(ReportingError, match="generation tokens"):
        _validate(comparison)
    del run["generation_provenance"]
    with pytest.raises(ReportingError, match="cache-aware run requires generation provenance"):
        _validate(comparison)

    # A coherent native observation can also have endpoint generation and offline embedding.
    projected = projection.to_dict()
    as_object(projected["generation_cache"])["source"] = "endpoint"
    for row in map(as_object, as_array(projected["observations"])):
        evidence = as_object(row["cache"])
        evidence["source"] = "endpoint"
        for component in ("prompt", "completion"):
            token = as_object(as_object(row["tokens"])[component])
            token["source"] = "endpoint"
    assert _validate(projected) == projected
    row = as_object(as_array(projected["observations"])[0])
    as_object(row["cache"])["model_confirmed"] = False
    _refresh_cache(projected)
    with pytest.raises(ReportingError, match="inconsistent cache observation"):
        _validate(projected)


def _summary(usage: list[CacheUsage]) -> dict[str, Json]:
    return summarize_cache(
        [
            {
                "status": "completed",
                "request_attempted": True,
                "cache": {"usage": item.to_dict(), "activity": item.activity, "attempt": None},
                "timings": {"generation_ms": {}, "end_to_end_ms": {}},
            }
            for item in usage
        ]
    )


def _validate_partition(summary: dict[str, Json], attempted: int) -> None:
    activity = {name: int(str(n)) for name, n in as_object(summary["activity"]).items()}
    _validate_cache_partition_summary(summary, attempted, activity)


@given(st.lists(st.builds(CacheUsage, *[st.none() | st.integers(0, 256)] * 4), max_size=12))
def test_partition_bounds_admit_realizable_partial_summaries(usage: list[CacheUsage]) -> None:
    _validate_partition(_summary(usage), len(usage))


def test_positive_read_on_incomplete_row_cannot_enter_complete_numerator() -> None:
    summary = _summary([CacheUsage(20, 0, 0, 1), CacheUsage(5, None, 7, 1)])
    _validate_partition(summary, 2)
    fraction = as_object(summary["cache_read_fraction"])
    fraction.update(read_tokens=7, value=0.35)
    with pytest.raises(ValueError, match="known token totals"):
        _validate_partition(summary, 2)
