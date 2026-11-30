from dataclasses import replace
from itertools import count
from pathlib import Path

import pytest

from contextra import load_result, run_experiment
from contextra.config import make_strategies
from contextra.dataset import ExecutionQuestion
from contextra.embeddings import EmbeddingError, EmbeddingRequest, EmbeddingResponse
from contextra.jsonio import Json, as_number, as_object, canonical
from contextra.providers import GenerationRequest, GenerationResponse, ProviderError
from contextra.strategies import ContextResult, FullContext, HybridRAG
from tests.helpers import RecordingEmbedding, RecordingProvider, hybrid_config, rows


def interrupt(*args: object) -> None:
    raise KeyboardInterrupt


@pytest.mark.parametrize("where", ["preparation", "routing", "lexical", "generation"])
def test_hybrid_interruption_retains_reached_stages(
    where: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = hybrid_config({"hybrid": {"full_context_max_tokens": 1}})
    (strategy,) = make_strategies(settings, lambda: 0)
    assert isinstance(strategy, HybridRAG)
    provider = RecordingProvider(settings)
    hooks: dict[str, tuple[object, str]] = {
        "preparation": (strategy, "prepare"),
        "routing": (strategy, "decide"),
        "lexical": (strategy.lexical, "build_context"),
        "generation": (provider, "behavior"),
    }
    target, name = hooks[where]
    monkeypatch.setattr(target, name, interrupt)
    result = run_experiment(settings, strategies=[strategy], provider=provider, output_dir=tmp_path)
    assert load_result(next(tmp_path.glob("*/result.json"))).to_dict() == result.to_dict()
    first, *pending = rows(result)
    routing, timing = as_object(first["routing"]), as_object(first["timings"])
    assert result.run["status"] == first["status"] == "interrupted"
    assert (
        routing["state"]
        == {
            "preparation": "not_reached",
            "routing": "interrupted",
            "lexical": "selected",
            "generation": "selected",
        }[where]
    )
    assert routing["lexical_retrieval_started"] is (where in ("lexical", "generation"))
    assert first["request_attempted"] is (where == "generation")
    if where != "preparation":
        assert as_number(as_object(timing["routing_ms"])["value"]) >= 0
    assert all(as_object(r["routing"])["state"] == "not_reached" for r in pending)
    assert as_object(result.to_dict()["hybrid_preparation"])["status"] == (
        "interrupted" if where == "preparation" else "completed"
    )
    assert not strategy.full.corpus and not strategy.lexical.passages


def test_pending_hybrid_preparation_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = hybrid_config({"strategies": {"enabled": ["lexical_rag", "hybrid"]}})
    lexical, hybrid = make_strategies(settings, lambda: 0)
    monkeypatch.setattr(lexical, "prepare", interrupt)
    result = run_experiment(settings, strategies=[lexical, hybrid])
    assert as_object(result.to_dict()["hybrid_preparation"])["status"] == "skipped"
    elapsed = as_object(as_object(result.to_dict()["strategy_preparation_ms"])["hybrid"])
    assert elapsed["origin"] == "unavailable" and "value" not in elapsed


@pytest.mark.parametrize("category", ["timeout", "authentication"])
def test_generation_failures_do_not_change_route(category: str, tmp_path: Path) -> None:
    settings = hybrid_config({"hybrid": {"full_context_max_tokens": 1}})

    def fail(request: GenerationRequest) -> GenerationResponse:
        raise ProviderError(category)

    provider = RecordingProvider(settings, fail)
    result = run_experiment(settings, provider=provider, output_dir=tmp_path)
    assert load_result(next(tmp_path.glob("*/result.json"))).to_dict() == result.to_dict()
    observations = rows(result)
    assert observations[0]["status"] == "failed"
    assert as_object(observations[0]["routing"])["route"] == "lexical_rag"
    assert len(provider.calls) == (1 if category == "authentication" else 12)
    assert observations[1]["status"] == ("skipped" if category == "authentication" else "failed")


def test_dense_fatal_failure_does_not_stop_hybrid(tmp_path: Path) -> None:
    settings = hybrid_config(
        {
            "strategies": {"enabled": ["dense_rag", "hybrid"]},
            "embedding": {"kind": "offline", "authorize_injected_provider": True},
        }
    )

    def fail(request: EmbeddingRequest) -> EmbeddingResponse:
        raise EmbeddingError("authentication")

    result = run_experiment(
        settings, embedding_provider=RecordingEmbedding(settings, fail), output_dir=tmp_path
    )
    assert load_result(next(tmp_path.glob("*/result.json"))).to_dict() == result.to_dict()
    assert all(r["status"] == "completed" for r in rows(result) if r["strategy_id"] == "hybrid")


@pytest.mark.parametrize("first_strategy", ["hybrid", "full_context"])
def test_v3_generation_timer_interruption_preserves_attempt(
    first_strategy: str, tmp_path: Path
) -> None:
    enabled: list[Json] = (
        ["hybrid", "full_context"] if first_strategy == "hybrid" else ["full_context", "hybrid"]
    )
    settings = hybrid_config(
        {"strategies": {"enabled": enabled}, "hybrid": {"full_context_max_tokens": 2048}}
    )
    provider = RecordingProvider(settings)
    ticks = count()
    interrupted = False

    def clock() -> int:
        nonlocal interrupted
        if provider.calls and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        return next(ticks)

    result = run_experiment(settings, provider=provider, output_dir=tmp_path, clock=clock)
    first, *pending = rows(result)
    assert len(provider.calls) == 1
    assert first["status"] == "interrupted" and first["request_attempted"] is True
    assert "answer" in first
    elapsed = as_object(as_object(first["timings"])["generation_ms"])
    assert elapsed["origin"] == "unavailable" and "value" not in elapsed
    assert all(row["status"] == "interrupted" for row in pending)
    assert load_result(next(tmp_path.glob("*/result.json"))).to_dict() == result.to_dict()


@pytest.mark.parametrize("first_strategy", ["hybrid", "full_context"])
def test_v3_partial_context_has_no_unfinalized_prompt_estimate(
    first_strategy: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    enabled: list[Json] = (
        ["hybrid", "full_context"] if first_strategy == "hybrid" else ["full_context", "hybrid"]
    )
    settings = hybrid_config(
        {"strategies": {"enabled": enabled}, "hybrid": {"full_context_max_tokens": 1}}
    )
    monkeypatch.setattr("contextra.runner.render_user", interrupt)
    result = run_experiment(settings, output_dir=tmp_path)
    first = rows(result)[0]
    assert first["status"] == "interrupted" and first["request_attempted"] is False
    assert as_object(first["delivered_context"])["segments"]
    assert as_object(first["budget_check"])["origin"] == "not_applicable"
    tokens = as_object(first["tokens"])
    assert as_object(tokens["context"])["origin"] == "estimated"
    assert as_object(tokens["prompt"])["origin"] == "not_applicable"
    assert load_result(next(tmp_path.glob("*/result.json"))).to_dict() == result.to_dict()


def test_v3_preserves_injected_baseline_trace_contract(tmp_path: Path) -> None:
    class CustomTraceFullContext(FullContext):
        def build_context(self, question: ExecutionQuestion) -> ContextResult:
            context = super().build_context(question)
            # A custom trace may record ordering without making the built-in
            # document count claims.
            trace = {"strategy": "full_context", "document_order": context.trace["document_order"]}
            return replace(context, trace_json=canonical(trace))

    settings = hybrid_config({"strategies": {"enabled": ["full_context", "hybrid"]}})
    _, hybrid = make_strategies(settings, lambda: 0)
    result = run_experiment(
        settings, strategies=[CustomTraceFullContext(), hybrid], output_dir=tmp_path
    )
    assert load_result(next(tmp_path.glob("*/result.json"))).to_dict() == result.to_dict()
