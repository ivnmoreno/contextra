from contextra.accounting import embedding_cost, embedding_tokens, sum_embedding_measurements
from contextra.jsonio import Json


def test_known_usage_and_price_keep_origins_and_zero_distinct() -> None:
    reported = embedding_tokens(("ignored for reported size",), 6, False)
    estimated = embedding_tokens(("🙂x", "1234"), None, False)
    assert reported["value"] == 6 and reported["origin"] == "provider_reported"
    assert estimated["value"] == 3 and estimated["origin"] == "estimated"
    combined = sum_embedding_measurements([reported, estimated])
    assert combined["value"] == 9
    assert combined["by_origin"] == {"provider_reported": 6, "estimated": 3}
    assert embedding_cost(combined, None, False)["origin"] == "unavailable"
    priced: dict[str, Json] = {
        "pricing_id": "usd",
        "currency": "USD",
        "embedding_per_million_tokens": 200000,
    }
    assert embedding_cost(combined, priced, False)["value"] == 1.8
    assert (
        embedding_cost(combined, priced | {"embedding_per_million_tokens": 0}, True)["value"] == 0
    )


def test_exact_cost_oracle_simulated_sources_and_clock_independence() -> None:
    import math

    import pytest

    from contextra import load_builtin_dataset, run_experiment
    from contextra.accounting import cost
    from contextra.jsonio import as_number, as_object
    from contextra.results import aggregate_v2
    from tests.helpers import dense_config

    prices: dict[str, Json] = {
        "pricing_id": "pplx-v2-oracle",
        "currency": "USD",
        "embedding_per_million_tokens": 0.02,
    }
    corpus_tok = embedding_tokens(("corpus text",), 120, False, source="endpoint")
    q1_tok = embedding_tokens(("query one",), 10, False, source="endpoint")
    q2_tok = embedding_tokens(("query two",), 20, False, source="endpoint")
    query_total = sum_embedding_measurements([q1_tok, q2_tok])
    combined = sum_embedding_measurements([corpus_tok, query_total])

    corpus_cost = embedding_cost(corpus_tok, prices, False)
    query_cost = embedding_cost(query_total, prices, False)
    total_cost = embedding_cost(combined, prices, False)
    assert corpus_tok["source"] == "endpoint"
    assert query_total["value"] == 30 and combined["value"] == 150
    assert math.isclose(as_number(corpus_cost["value"]), 0.0000024, rel_tol=1e-12)
    assert math.isclose(as_number(query_cost["value"]), 0.0000006, rel_tol=1e-12)
    assert math.isclose(as_number(total_cost["value"]), 0.000003, rel_tol=1e-12)
    assert corpus_cost["labeling"] == "calculated_from_supplied_pricing"

    # Simulated transport usage must always label costs as illustrative.
    sim_tok = embedding_tokens(("sim corpus",), 120, False, source="simulated_transport")
    assert sim_tok["source"] == "simulated_transport"
    assert embedding_cost(sim_tok, prices, True)["labeling"] == "illustrative_offline"

    with pytest.raises(ValueError, match="invalid embedding token source"):
        embedding_tokens(("a",), 1, False, source="custom")

    zero_tok = embedding_tokens(("a",), 0, False, source="simulated_transport")
    assert zero_tok["origin"] == "provider_reported" and zero_tok["value"] == 0
    assert zero_tok["source"] == "simulated_transport"
    est_tok = embedding_tokens(("abcd",), None, False, source="simulated_transport")
    assert est_tok["origin"] == "estimated" and est_tok["value"] == 1
    assert "source" not in est_tok

    mixed = sum_embedding_measurements([zero_tok, est_tok])
    assert mixed["origin"] == "mixed"
    assert mixed["by_origin"] == {"provider_reported": 0, "estimated": 1}
    assert mixed["source"] == "simulated_transport"
    assert mixed["method"] == "utf8-bytes-div4-v1"

    end_tok = embedding_tokens(("b",), 5, False, source="endpoint")
    with pytest.raises(ValueError, match="mixed simulated and endpoint"):
        sum_embedding_measurements([zero_tok, end_tok])

    missing_only = sum_embedding_measurements([{"origin": "unavailable", "reason": "failed"}])
    assert missing_only["origin"] == "unavailable" and missing_only["unavailable_components"] == 1
    not_app = sum_embedding_measurements([{"origin": "not_applicable", "reason": "skipped"}])
    assert not_app["origin"] == "not_applicable"

    row_toks: dict[str, Json] = {
        "prompt": {"origin": "estimated", "value": 10},
        "completion": {"origin": "estimated", "value": 2},
        "context": {"origin": "estimated", "value": 5},
    }
    prep: dict[str, Json] = {"tokens": sum_embedding_measurements([sim_tok])}
    rows_in: list[dict[str, Json]] = [
        {
            "question_id": f"q{i}",
            "strategy_id": "dense_rag",
            "status": "completed",
            "request_attempted": True,
            "timings": {
                "end_to_end_ms": {"origin": "measured", "value": 1.0},
                "retrieval_ms": {"origin": "measured", "value": 0.2},
                "generation_ms": {"origin": "measured", "value": 0.5},
                "query_embedding_ms": {"origin": "measured", "value": 0.3},
                "similarity_search_ms": {"origin": "measured", "value": 0.2},
            },
            "tokens": row_toks,
            "cost": cost(row_toks, None, True, True),
            "embedding": {
                "tokens": sum_embedding_measurements(
                    [embedding_tokens(("q",), 15, False, source="simulated_transport")]
                )
            },
        }
        for i in (1, 2)
    ]
    evals: list[dict[str, Json]] = [
        {
            "question_id": f"q{i}",
            "strategy_id": "dense_rag",
            "outcome": "correct",
            "reference": {"answerable": True},
            "evidence": {"origin": "calculated", "coverage": 1.0},
        }
        for i in (1, 2)
    ]
    agg = as_object(
        aggregate_v2(rows_in, evals, prep, prices, False, illustrative_cost=True)["dense_rag"]
    )
    total = as_object(as_object(as_object(agg["embedding"])["cost"])["total"])
    assert math.isclose(as_number(total["value"]), 0.000003, rel_tol=1e-12)
    assert total["labeling"] == "illustrative_offline"

    import itertools

    ds = load_builtin_dataset("semantic-v1")
    left = itertools.count(100, 1_000_000)
    right = itertools.count(500, 3_000_000)
    res_a = run_experiment(dense_config(), dataset=ds, clock=lambda: next(left))
    res_b = run_experiment(dense_config(), dataset=ds, clock=lambda: next(right))
    assert (
        res_a.to_dict()["deterministic_content_sha256"]
        == res_b.to_dict()["deterministic_content_sha256"]
    )
