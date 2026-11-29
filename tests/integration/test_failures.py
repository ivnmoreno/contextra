from itertools import count

import pytest

from contextra.jsonio import as_array, as_object
from contextra.providers import CATEGORIES, GenerationRequest, GenerationResponse, ProviderError
from contextra.runner import run_experiment
from tests.helpers import RecordingProvider, config, rows


@pytest.mark.parametrize("category", CATEGORIES)
def test_categories_continuation_and_fatal_auth(category: str) -> None:
    settings = config()

    def fail(request: GenerationRequest) -> GenerationResponse:
        raise ProviderError(category)

    provider = RecordingProvider(settings, fail)
    result = run_experiment(settings, provider=provider)
    outcomes = rows(result)
    assert result.run["status"] == "partial"
    assert outcomes[0]["failure_category"] == category
    fatal = category in ("authentication", "access_denied")
    if fatal:
        assert len(provider.calls) == 1
        assert all(
            o["status"] == "skipped"
            and o["reason"] == f"aborted after {category.replace('_', ' ')} failure"
            for o in outcomes[1:]
        )
    else:
        assert len(provider.calls) == 24
        assert all(o["status"] == "failed" for o in outcomes)
    for e in as_array(result.to_dict()["evaluation"]):
        assert as_object(e)["outcome"] == "not_evaluated"
        assert "answer_score" not in as_object(e)


def test_interruption_preserves_completed_and_inflight_resources() -> None:
    settings = config()
    calls = 0

    def interrupt(request: GenerationRequest) -> GenerationResponse:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return GenerationResponse("answer")

    provider = RecordingProvider(settings, interrupt)
    ticks = count(step=1_000_000)
    result = run_experiment(settings, provider=provider, clock=lambda: next(ticks))
    observations = rows(result)
    assert result.run["status"] == "interrupted"
    assert observations[0]["status"] == "completed"
    assert observations[1]["status"] == "interrupted"
    assert len(provider.calls) == 2
    assert "value" in as_object(as_object(observations[1]["timings"])["generation_ms"])
    assert all(
        o["status"] == "interrupted" and o["request_attempted"] is False for o in observations[2:]
    )
    assert all(
        "value" not in as_object(as_object(o["timings"])["end_to_end_ms"]) for o in observations[2:]
    )


def test_both_strategies_over_budget_make_no_calls() -> None:
    settings = config(
        {"budget": {"context_window_tokens": 2}, "generation": {"max_output_tokens": 1}}
    )
    provider = RecordingProvider(settings)
    result = run_experiment(settings, provider=provider)
    assert not provider.calls
    assert all(o["status"] == "incompatible" for o in rows(result))
