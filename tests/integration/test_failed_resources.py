from itertools import count

from contextra.jsonio import as_object
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError, Usage
from contextra.runner import run_experiment
from tests.helpers import RecordingProvider, config, rows


def test_failed_usage_and_partial_costs_are_preserved() -> None:
    settings = config(
        {
            "strategies": {"enabled": ["full_context"]},
            "pricing": {
                "pricing_id": "failure-prices",
                "currency": "USD",
                "input_per_million_tokens": 2,
                "output_per_million_tokens": 4,
            },
        }
    )

    def fail(request: GenerationRequest) -> GenerationResponse:
        raise ProviderError("timeout", usage=Usage(100, None))

    provider = RecordingProvider(settings, fail)
    ticks = count(step=1_000_000)
    result = run_experiment(settings, provider=provider, clock=lambda: next(ticks))
    for row in rows(result):
        assert row["status"] == "failed"
        assert as_object(as_object(row["tokens"])["prompt"])["value"] == 100
        assert as_object(as_object(row["tokens"])["completion"])["origin"] == "unavailable"
        assert as_object(as_object(row["timings"])["generation_ms"])["value"] == 1
        total = as_object(as_object(row["cost"])["total"])
        assert total["value"] == 0.0002 and total["completeness"] == "partial"
    group = as_object(as_object(result.to_dict()["aggregates"])["full_context"])
    assert as_object(group["cost"])["completeness"] == "partial"
    assert as_object(group["latency_ms"])["n"] == 0
    assert as_object(as_object(group["attempted_execution_ms"])["generation_ms"])["value"] == 12
    assert (
        as_object(as_object(group["attempted_execution_ms"])["retrieval_ms"])["origin"]
        == "not_applicable"
    )


def test_unsent_context_size_is_not_consumption() -> None:
    settings = config(
        {"budget": {"context_window_tokens": 2}, "generation": {"max_output_tokens": 1}}
    )
    result = run_experiment(settings)
    assert all(
        as_object(as_object(o["cost"])["total"])["origin"] == "not_applicable" for o in rows(result)
    )
    for group in as_object(result.to_dict()["aggregates"]).values():
        assert as_object(as_object(as_object(group)["tokens"])["prompt"])["n"] == 0
