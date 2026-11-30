import pytest

from contextra import run_experiment
from contextra.dataset import Corpus
from contextra.jsonio import as_object
from contextra.strategies import LexicalRAG
from tests.helpers import hybrid_config, rows


def test_eager_preparation_does_not_count_as_query_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = hybrid_config(
        {
            "strategies": {"enabled": ["hybrid", "lexical_rag"]},
            "hybrid": {"full_context_max_tokens": 2048},
        }
    )
    prepare = LexicalRAG.prepare
    instances = []

    def observed(self: LexicalRAG, corpus: Corpus) -> None:
        instances.append(self)
        prepare(self, corpus)

    monkeypatch.setattr(LexicalRAG, "prepare", observed)
    result = run_experiment(settings, clock=lambda: 0)
    data = result.to_dict()
    assert len(instances) == 2 and instances[0] is not instances[1]
    assert as_object(as_object(data["strategy_preparation_ms"])["hybrid"])["value"] == 0
    aggregates = as_object(as_object(data["aggregates"])["hybrid"])
    routing = as_object(aggregates["routing"])
    assert routing["route_counts"] == {"full_context": 12, "lexical_rag": 0, "no_decision": 0}
    assert routing["lexical_retrieval_started"] == routing["extra_generation_attempts"] == 0
    assert as_object(as_object(aggregates["routing_timings"])["routing_ms"])["value"] == 0
    assert all(
        as_object(as_object(o["timings"])["retrieval_ms"])["origin"] == "not_applicable"
        for o in rows(result)
        if o["strategy_id"] == "hybrid"
    )


def test_incompatible_lexical_route_records_only_actual_work() -> None:
    settings = hybrid_config(
        {
            "hybrid": {"full_context_max_tokens": 300},
            "budget": {"context_window_tokens": 300},
            "pricing": {
                "pricing_id": "fixture",
                "currency": "USD",
                "input_per_million_tokens": 1,
                "output_per_million_tokens": 2,
            },
        }
    )
    result = run_experiment(settings)
    g = as_object(as_object(result.to_dict()["aggregates"])["hybrid"])
    routing = as_object(g["routing"])
    lexical = as_object(as_object(routing["by_route"])["lexical_rag"])
    assert routing["lexical_retrieval_started"] == 12
    assert as_object(as_object(lexical["status_counts"])["value"])["incompatible"] == 12
    assert as_object(as_object(lexical["tokens"])["prompt"])["n"] == 0
    assert as_object(lexical["cost"])["origin"] == "unavailable"
    assert all(
        as_object(as_object(o["tokens"])["prompt"])["scope"] == "not_submitted"
        for o in rows(result)
    )
